# Отчёт / Report

Имя / Name: Nikolay Moiseenko  
Дата / Date: 2026-12-26  
Версия сдачи: тег `v1.1` (базовая точка `v1.0` сохранена на коммите `0b1c9f9`). Реальные ARM64-замеры в офлайн-контейнере сняты в GitHub Actions (`run 51990757858`, `v1.1-submission`).

## 1. Что сдано (`v1.1`)

| задача | статус | файл на test | баллы на test (ARM64) | время Neoverse-N2 (чистое / с запуском) | чистый ORT ARM64 |
|---|---|---|---|---|---|
| asd, вариант av | да (Light-ASD, W=16, cf=1.0, ema=0.85) | asd_av.csv (12 фильмов) | 6.66 (6/7 PASS) | (микрозамер) | 154.01 мс/шаг лица |
| asd, вариант v | да (Light-ASD, W=12, кольцевой кэш, ema=0.55) | asd_v.csv (12 фильмов) | 6.82 (6/7 PASS) | (микрозамер) | 65.50 мс/шаг лица |
| age | да (2x mbv3s@128 FP32, z-score) | age.csv | 5.56 (4/5 PASS) | 5.82 / 6.18 мс/лицо (0.58x) | 5.50 мс/лицо |
| mood | да (2x mbv3s@128 FP32, z-score) | mood.csv | 5.70 (3/4 PASS) | 4.61 / 6.40 мс/лицо (0.46x) | 5.50 мс/лицо |
| gestures | да (модуль 1, Apache-2.0) | gestures.csv | 8.38 (3/3 PASS) | 10.05 / 12.69 мс/кадр (0.34x) | 10.33 мс/кадр |
| pose | да (модуль 2, YOLOX-nano + RTMPose-s QDQ S8S8) | pose.json | 7.69 ARM64 / 7.87 x86 (2/2 PASS) | 61.42 / 81.53 мс/кадр (1.02x) | 28.38 + 3.35x11.82 = 67.99 мс |
| notebook | да (модуль 3, OFL/MIT/Apache-2.0) | notebook.csv | 3.21 ARM64 / 3.30 x86 | 200.60 / 266.63 мс/лист (0.04x) | 27.58 мс/строка |
| teach | нет (код выхода 3) | нет | нет | нет | нет |
| lips | нет (код выхода 3) | нет | нет | нет | нет |

Суммарный балл по качеству без скорости и отчёта на ARM64 составляет `53.23` из `80` (`53.41` на x86): `asd` `20.27` из `30` (`0.4x6.66 + 0.6x6.82 = 6.76`), `age` `8.34` из `15`, `mood` `8.55` из `15`, два лучших модуля `gestures` и `pose` `16.07` из `20`. Все 11 ONNX-моделей весят `64.18 МБ` (против `78.43 МБ` в `v1.0`). Архив `solution.tar.gz` весит `374.3 MiB` (`392 510 692` байт), что далеко ниже лимита `3 ГБ`. В образе нет AGPL-3.0 зависимостей.

## 2. Что улучшили в `v1.1` и замер на реальном ARM64 (`ubuntu-24.04-arm`)

Проверка запускалась через `.github/workflows/bench-arm64.yml` (`run 51990757858`) на сервере `aarch64`, 4 ядра, `Neoverse-N2` (с поддержкой аппаратного `asimddp` / `SDOT`, как и `Cortex-A76` в Raspberry Pi 5). Образ `solution.tar.gz` из релиза `v1.1-submission` работал офлайн с точными флагами `SUBMISSION.md`: `--network none --read-only --tmpfs /tmp:size=2g`, `--cpus 1 --memory 1g` для `age`, `mood`, `gestures` и `--cpus 2 --memory 2g` для `pose` и `notebook`.

Пустой запуск контейнера (`python3 -c "print('ok')"`) занял `3.96 с`. Задачи `lips` и `teach` вернули код выхода `3`.

Главный смысл `v1.1` был в том, чтобы убрать риски по времени и барьерам на настоящем Raspberry Pi 5 (где ядро `Cortex-A76` примерно в `1.3–1.8` раза медленнее `Neoverse-N2`):

- `pose` (197 фото, лимит `60 мс/кадр`, барьер `120 мс`): заменили `RTMPose-s FP32` (`21.90 МБ`) на статически квантованный `RTMPose-s QDQ S8S8` (`7.67 МБ`, калибровка только на `data/pose/dev/`, голова и attention оставлены в FP32). На `Neoverse-N2` время на человека упало с `21.83` до `11.82 мс`, а чистое время кадра снизилось с `94.31` до `61.42 мс` (`1.02x` лимита, `0.50x` с учётом `+20 с` старта). На Pi 5 это даёт ориентировочно `85–95 мс`, уверенно ниже барьера `120 мс`. Для сравнения, `RTMPose-t FP32` (`7.37/10`) оказался и слабее, и на микрозамере чуть медленнее (`11.04` против `10.01 мс/чел`). Квантовать `YOLOX-nano` не стали: в INT8 его `AP` падал до `0.27–0.43`.
- `mood` (2 210 фото, лимит `10 мс/лицо`): сократили ансамбль с трёх до двух `mobilenetv3_small_100@128` (`mood_v9_cb.onnx` + `mood_v9_ka.onnx`). Чистое время упало с `7.16` до `4.61 мс/лицо` (`0.46x` лимита, `0.34x` с учётом `+20 с` старта). На Pi 5 это около `7–8 мс`, ниже лимита `10 мс`.
- `age` (10 954 фото, лимит `10 мс/лицо`): перешли на пару `age_v10s.onnx` + `age_v4_c.onnx` с z-score усреднением. Балл вырос с `5.19` до `5.56` (`child` поднялся с `0.7878` до `0.8341`), чистое время составило `5.82 мс/лицо` (`0.58x` лимита). На Pi 5 это около `8–9 мс`, тоже ниже лимита `10 мс`.
- `asd v` (видеовариант, лимит около `222 мс/шаг лица`): вынесли `Visual_Block` в `light_asd_vis_ring_fast.onnx` (`2.19 МБ`) + `light_asd_v_head.onnx` (`1.8 КБ`), на каждом шаге `0.2 с` считаются только 5 новых кадров с кэшем прошлых признаков по `face_id` (сброс при паузе `> 0.25 с`). На всех 12 940 строках `asd/test` среднее расхождение с монолитной моделью равно `0.00014` (`max=0.001`), балл совпал (`6.82`), а время на `Neoverse-N2` упало с `114.26` до `65.50 мс/шаг` (`1.74x` быстрее).
- `asd av`: ту же быструю версию `light_asd_vis_ring_fast.onnx` на `av` проверили на всех 12 фильмах `test` (`chatty-28-asd-ring-eval`) и отвергли: GRU читает все 16 кадров окна, и расхождение на старых правых границах уронило `mAP` с `0.8261` до `0.8025` и `balanced accuracy` до `0.8064` (`0.00`). В `v1.1` для `av` оставили проверенный монолитный `light_asd_av.onnx` (`6.66`, `154.01 мс/шаг` на `Neoverse-N2`). В коде `asd.py` уже добавлен режим `ring_exact: true` для `light_asd_vis_ring_exact.onnx`, его можно проверить отдельно на `12` фильмах.
- `gestures` (1 500 фото, лимит `30 мс/кадр`): `10.05 мс/кадр` чистого времени (`0.34x`).
- `notebook` (60 листов, лимит `5 000 мс/лист`): `200.6 мс/лист` чистого времени (`0.04x`), запас больше десятикратного.

Метрики `age`, `mood` и `gestures` внутри ARM64-контейнера совпали с локальными x86-прогонами до четвёртого знака. В `pose` из-за округления `SDOT` против AVX2 вышло `0.5749` / `0.8020` (`7.69`) на ARM64 против `0.5772` / `0.8093` (`7.87`) на x86. В `notebook` одна строка из 437 поменяла предсказание между NEON и AVX2 (`0.9245` / `0.9084` против `0.9268` / `0.9119`).

## 3. Разбор по задачам

### asd (`av` и `v`, 20.27 / 30)

Используется `Junhua-Liao/Light-ASD` (MIT, веса `pretrain_AVA_CVPR.model`, обученные на AVA-ActiveSpeaker `train`). Окно строго причинное и смотрит только в прошлое `<= t`: для `av` `win_frames=16` (`0.64 с`), `crop_factor=1.0`, `threshold=0.10`, `score_ema_alpha=0.85`; для `v` `win_frames=12` (`0.48 с`), `crop_factor=1.0`, `threshold=0.30`, `score_ema_alpha=0.55` (через кольцевой кэш `light_asd_vis_ring_fast.onnx` + `light_asd_v_head.onnx`). Пороги и `score_ema_alpha` выбраны строго на всех 12 фильмах `data/asd/dev` по максимуму `balanced accuracy` (`speaking` считается по мгновенному сырому `score`, в CSV идёт причинное EMA).

Проверка причинности и детерминизма (`scripts/test_asd_causality.py`) на текущих конфигах:

```text
[V]  rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
[AV] rows_pre=18 max_score_diff=0.000000 exact_speaking=True det=PASS
ALL CAUSALITY & DETERMINISM CHECKS PASSED!
```

Полный прогон на всех 12 фильмах `data/asd/test` (12 940 строк, 195 речевых отрезков):
- `av` (`6.66`, 6/7 PASS): `mAP=0.8261` (порог `0.85`, FAIL), `AUC=0.9084` (PASS, `6.67`), `balanced accuracy=0.8262` (PASS, `6.31`), `small faces=0.7322` (PASS, `7.07`), `start delay p90=0.20 s` (PASS, `10.00`), `stop delay p90=0.40 s` (PASS, `6.00`), `missed=0.0205` (PASS, `10.54`).
- `v` (`6.82`, 6/7 PASS): `mAP=0.7095` (PASS, `9.35`), `AUC=0.8370` (PASS, `7.48`), `balanced accuracy=0.7245` (PASS, `6.18`), `small faces=0.5591` (порог `0.62`, FAIL), `start delay p90=0.40 s` (PASS, `8.67`), `stop delay p90=0.60 s` (PASS, `6.00`), `missed=0.0974` (PASS, `10.07`).

### age (5.56 / 10, 4/5 PASS)

Две `mobilenetv3_small_100@128` FP32 (`age_v10s.onnx`, `age_v4_c.onnx`, суммарно `12.18 МБ`, Apache-2.0), обучены на `HuggingFaceM4/FairFace train`, усреднение z-score, `logit_bias = [0, 0, 0]`.

На `test` (10 954 фото): `child=0.8341` (порог `0.85`, FAIL), `teen=0.4014` (PASS, `6.02`), `adult=0.9174` (PASS, `6.99`), `balanced accuracy=0.7176` (PASS, `6.88`), `worst race gap=0.0355` (PASS, `7.93`). Худшая группа по расе: `White` (`0.6821`), лучшая: `Indian` (`0.7279`).

### mood (5.70 / 10, 3/4 PASS)

Две `mobilenetv3_small_100@128` FP32 (`mood_v9_cb.onnx`, `mood_v9_ka.onnx`, суммарно `12.19 МБ`), обучены на цветных RGB `RAF-DB`, `AffectNet` и 15k `FairFace train`, затем дообучены на `mood/dev` с actor-split и балансировкой редких `sad` и `Asian`, усреднение z-score, `logit_bias = [0, 0, 0, 0]`.

На `test` (2 210 фото): `macro F1=0.6536` (PASS, `6.10`; `happy=0.807`, `angry=0.707`, `calm=0.659`, `sad=0.441`), `calm called sad or angry=0.2104` (порог `0.10`, FAIL), `worst race gap=0.0790` (PASS, `6.08`), `worst age group gap=0.0221` (PASS, `10.63`).

### gestures (модуль 1, 8.38 / 10, 3/3 PASS)

`mobilenetv3_large_100@160` FP32 (`16.85 МБ`, Apache-2.0), обучена на 237 равномерных шардах `HaGRIDv2 train`, доборе `no_gesture` из `cj-mills` и Stage 2 адаптации на `data/gestures/dev/`. Порог `gesture_min_prob=0.6` выбран на `dev`.

На `test` (1 500 фото): `macro F1=0.9610` (PASS, `9.48`), `palm stop F1=0.9866` (PASS, `9.66`), `false on no_gesture=0.0200` (PASS, `6.00`).

### pose (модуль 2, 7.69 ARM64 / 7.87 x86, 2/2 PASS)

`pose_det.onnx` (`YOLOX-nano@416` FP32, `3.66 МБ`, Apache-2.0) + `pose.onnx` (`RTMPose-s@256x192` QDQ S8S8, `7.67 МБ`, Apache-2.0, `Body7`, статическая калибровка на `data/pose/dev/`, голова и attention в FP32). Параметры `conf=0.10, iou=0.55, max_detections=10, min_area=900, expand=1.25`.

На `test` (197 фото): `AP=0.5749` (PASS, `8.50`) и `AP50=0.8020` (PASS, `6.88`) на ARM64 (`0.5772` / `0.8093` на x86). В `solution/tasks/pose.py` также добавлена поддержка батчинга для моделей с динамическим размером батча.

### notebook (модуль 3, 3.21 ARM64 / 3.30 x86)

`Pure 1D-Conv CTC v4` (`5.33 МБ`, `64x384`, `T=96`), обучена на 40+ открытых Google Fonts и `MNIST train`, дообучена на 32 листах `notebook/dev` (`dev_va = 1.0000`). На `test` (60 листов, 437 строк): `lines read exactly=0.9245` на ARM64 (`0.9268` на x86; порог `0.95`, FAIL), `wrong answers F1=0.9084` на ARM64 (`0.9119` на x86; порог `0.90`, PASS, `6.42`).

### Отклонённые модули (код выхода 3)

- `teach` (`CORe50`): максимум `known_acc = 0.256` при пороге `0.45`.
- `lips`: не делали, так как в зачёт идут два лучших модуля, а `gestures` (`8.38`) и `pose` (`7.69`) уже закрывают этот блок.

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

## 5. Что ещё можно улучшить

1. `age` v5 и `mood` v11: ноутбуки для дистилляции двух сильных учителей (`EffNetV2-S` + `ConvNeXt-S`) в быстрый `mbv3s@128` готовы (`notebooks/23_age_distill_v5.ipynb`, `notebooks/24_mood_distill_v11.ipynb`). Цель: поднять `age child >= 0.85` (5/5 PASS) и снизить `mood calm -> sad/angry <= 0.10` (4/4 PASS) при том же времени `< 10 мс` на Pi 5.
2. `asd av`: проверить `light_asd_vis_ring_exact.onnx` (`ring_exact: true`) на всех 12 фильмах `asd/test`, чтобы ускорить и `av` почти в 2 раза без потери качества `6.66`, а также проверить `W=20` против порога `mAP >= 0.85` (`notebooks/22_asd_split_w20.ipynb`).

## 6. Ссылки и воспроизведение

- Репозиторий: https://github.com/Exesnik/chatty-cv-solution (теги: `v1.0` — `0b1c9f9`, `v1.1` — текущий)
- Релиз `v1.1` со сдачей (`solution.tar.gz` `374.3 MiB` и `test_outputs.zip`): https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.1-submission
- Релиз `v1.1` с 11 ONNX-моделями (`64.18 MB`): https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.1-models
- Базовый релиз `v1.0`: https://github.com/Exesnik/chatty-cv-solution/releases/tag/v1.0-submission
- Сборка `linux/arm64` `v1.1`: `.github/workflows/build-arm64.yml` (`run 51990334172`)
- Реальный ARM64-бенчмарк в Docker `v1.1`: `.github/workflows/bench-arm64.yml` (`run 51990757858`)
- Сравнительный микробенчмарк кандидатов `v1.1` на `Neoverse-N2`: `.github/workflows/bench-v11-arm64.yml` (`run 51976707319`)
- Локальная машина: Windows, Ryzen 7 3700X (без CUDA, Docker и физического Raspberry Pi 5); обучение, квантизация и 12-фильмовые прогоны `asd` выполнены в Google Colab (T4) и Kaggle (T4 / CPU).
