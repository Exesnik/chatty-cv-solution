# TRAINING.md — все данные и веса решения / all data and weights

Укажите ВСЁ, что использует образ или на чём учили модели образа, включая готовые веса, которые учили не вы.  
List EVERYTHING the image uses or was trained on, including third-party pretrained weights.

## Наборы данных / Datasets
| название / name | ссылка / link | версия, части (train/val/...) | для какой задачи | лицензия |
|---|---|---|---|---|
| **FairFace** (`HuggingFaceM4/FairFace`, `0.25`) | https://huggingface.co/datasets/HuggingFaceM4/FairFace | **`train` split only** (~86 744 фото; `val` / `test` не использовались) | `age` | CC BY 4.0 |
| **CREMA-D** (через `data/mood/dev/` архива задания) | https://github.com/CheyneyComputerScience/CREMA-D | только `data/mood/dev/` (разбиение `train`/`val` строго по `actor`; `test` актёры не использовались) | `mood` | ODbL / DbCL |
| **COCO 2017** (косвенно, через готовые веса `yolo11s-pose.pt`) | https://cocodataset.org/ | train2017 (авторы Ultralytics) | `pose` | CC BY 4.0 (разметка) |
| **HaGRIDv2** (косвенно, через готовые веса `YOLOv10n_gestures.pt`) | https://github.com/hukenovs/hagrid | полный train HaGRIDv2 (авторы `hukenovs/hagrid`) | `gestures` | Лицензия HaGRID (CC BY-SA 4.0-совместимая) |
| **AVA-ActiveSpeaker / TalkSet** (косвенно, через готовые веса `Light-ASD`) | https://github.com/Junhua-Liao/Light-ASD | `finetuning_TalkSet.model` (TalkSet: LRS3 + VoxCeleb2; предобучено на AVA-ActiveSpeaker `train` авторами Light-ASD) | `asd` (`av` и `v`) | MIT (код/веса Light-ASD); CC BY 4.0 (разметка AVA) |
| **CORe50** (только для оценки отложенного модуля `teach`, в образ не входит) | https://vlomonaco.github.io/core50/ | `dev` / `test` (не использовался для обучения) | *(не сдаётся)* | CC BY 4.0 |

## Готовые веса / Pretrained weights
| модель / model | ссылка / link | на каких данных учена (по описанию авторов) | для какой задачи | лицензия |
|---|---|---|---|---|
| `timm/mobilenetv3_large_100` | https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k | ImageNet-1k (инициализация, далее дообучена на FairFace `train`) | `age` | Apache-2.0 |
| `HSEmotion enet_b0_8_best_afew.pt` (`tf_efficientnet_b0`) | https://github.com/av-savchenko/face-emotion-recognition | AffectNet (8 эмоций, инициализация, далее дообучена на `data/mood/dev/`) | `mood` | Apache-2.0 |
| `Junhua-Liao/Light-ASD` (`finetuning_TalkSet.model` / `pretrain_AVA_CVPR.model`) | https://github.com/Junhua-Liao/Light-ASD | AVA-ActiveSpeaker train + TalkSet (VoxCeleb2 + LRS3) — используется со **строго причинным окном `[t − 0.8 с, t]`** | `asd` (`av` и `v`) | MIT |
| `Ultralytics yolo11s-pose.pt` (экспорт ONNX `@640`) | https://github.com/ultralytics/ultralytics | COCO Keypoints 2017 (`train`) | `pose` | **AGPL-3.0** *(отмечено в отчёте `results.md`)* |
| `hukenovs/hagrid YOLOv10n_gestures.pt` (экспорт ONNX `@416`) | https://github.com/hukenovs/hagrid | HaGRIDv2 (34 класса, отображены в 9 жестов Chatty + `no_gesture`) | `gestures` | HaGRID / AGPL-3.0 (Ultralytics YOLOv10) *(отмечено в `results.md`)* |

> **Примечание о пересечениях:**  
> - Для `pose` (`yolo11s-pose.pt`), `gestures` (`YOLOv10n_gestures.pt`) и `asd` (`Light-ASD`) используются готовые веса авторов, которые могли видеть исходные датасеты (COCO, HaGRIDv2, AVA-ActiveSpeaker). Мы честно указываем это в соответствии с `README.md` §6 и `SUBMISSION.md` §3.6; итоговое ранжирование организаторов выполняется на скрытых данных.  
> - Модели `age` и `mood` обучались **строго без `test`**.

## Данные задания / Task data
* Учили ли на `dev`: **да** (`mood`: дообучение с `actor`-aware `val` внутри `dev`; калибровка порогов `age`, `mood`, `gestures` — строго на `dev`).
* На `test` учить нельзя: **`test` НЕ использовался ни для обучения, ни для выбора чекпоинтов ни в одной задаче.**
* Из AVA-ActiveSpeaker использовали только train: **да** (при собственном baseline v1 учились только на `data/asd/dev`, фильмы `test` исключены; для финального Light-ASD используются готовые веса авторов, см. таблицу выше).
* Фильмы `test` (`data/asd/test/manifest.tsv`) из обучения исключили: **да** (в собственном обучении v1); для готовых весов `Light-ASD` (`finetuning_TalkSet.model` / `pretrain_AVA_CVPR.model`) задекларировано выше.  
  Films listed in `data/asd/test/manifest.tsv` were excluded from our own training: **yes** (v1 baseline). Pretrained `Light-ASD` weights are declared above.
