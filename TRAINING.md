# TRAINING.md — все данные и веса решения / all data and weights

Укажите ВСЁ, что использует образ или на чём учили модели образа, включая готовые веса, которые учили не вы.  
List EVERYTHING the image uses or was trained on, including third-party pretrained weights.

## Наборы данных / Datasets
| название / name | ссылка / link | версия, части (train/val/...) | для какой задачи | лицензия |
|---|---|---|---|---|
| **FairFace** (`HuggingFaceM4/FairFace`, `0.25`) | https://huggingface.co/datasets/HuggingFaceM4/FairFace | **`train` split only** (~86 744 фото; `val` / `test` не использовались); 15k replay в `mood_v9_cb`; также подбор `age logit_bias = [0.25, -0.175, 0.0]` на внутреннем 5k сплите `train` | `age` (`age_v5_kd_a.onnx`, `age_v4_c.onnx`), `mood` (`mood_v9_cb.onnx`) | CC BY 4.0 |
| **RAF-DB** (`deanngkl/raf-db-7emotions`, `shuvoalok/raf-db-dataset`) | https://huggingface.co/datasets/deanngkl/raf-db-7emotions | RGB эмоции (neutral→calm, happiness→happy, sadness→sad, anger/disgust→angry; пересечений с CREMA-D нет) | `mood` (`mood_v9_cb.onnx`, `mood_v9_ka.onnx`) | Non-commercial research *(отмечено в `results.md`)* |
| **AffectNet** (`fatihkgg/affectnet-yolo-format`) | https://www.kaggle.com/datasets/fatihkgg/affectnet-yolo-format | RGB эмоции (`YOLO_format`, 4 класса; пересечений с CREMA-D нет) | `mood` (`mood_v9_ka.onnx`, и при наличии `kagglehub` в `cb`) | Academic / non-commercial *(отмечено в `results.md`)* |
| **CREMA-D** (через `data/mood/dev/` архива задания) | https://github.com/CheyneyComputerScience/CREMA-D | только `data/mood/dev/` (actor-aware split внутри `dev`, балансировка `sad` и `Asian`; `test` актёры не использовались) | `mood` (`mood_v9_cb.onnx`, `mood_v9_ka.onnx`) | ODbL / DbCL |
| **HaGRIDv2** (`testdummyvt/hagRIDv2_512px`) | https://huggingface.co/datasets/testdummyvt/hagRIDv2_512px | **`train` split** (237 равномерных паркет-шардов по всем 10 классам Chatty + доп. скан `no_gesture`) | `gestures` (`gestures.onnx`) | CC BY-SA 4.0-совм. (HaGRID) |
| **HaGRID `no_gesture`** (`cj-mills/hagrid-classification-512p-no-gesture-150k`) | https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k | добор класса `no_gesture` | `gestures` (`gestures.onnx`) | CC BY-SA 4.0 |
| **Данные `data/gestures/dev/`** (архив задания) | архив тестового задания | только `dev` (Stage 2 адаптация под кадрирование Chatty 4:3; `test` не использовался) | `gestures` (`gestures.onnx`) | согласно лицензии задания |
| **Google Fonts** (40+ рукописных шрифтов) | https://github.com/google/fonts | синтетический рендер арифметических строк + тетрадной клетки | `notebook` (`notebook_crnn.onnx`) | SIL OFL / Apache-2.0 |
| **MNIST** (`torchvision.datasets.MNIST`) | http://yann.lecun.com/exdb/mnist/ | **`train` split only** (цифры 0–9 для синтетических примеров) | `notebook` (`notebook_crnn.onnx`) | CC BY-SA 3.0 |
| **Данные `data/notebook/dev/`** (архив задания) | архив тестового задания | только `dev` (Stage 2 адаптация, строгий sheet split `32` train / `8` val; `test` не использовался) | `notebook` (`notebook_crnn.onnx`) | согласно лицензии задания |
| **AVA-ActiveSpeaker** (косвенно, через готовые веса `Light-ASD`) | https://github.com/Junhua-Liao/Light-ASD | `pretrain_AVA_CVPR.model` (обучено авторами Light-ASD на AVA-ActiveSpeaker `train`) | `asd` (`av` и `v`) | MIT (код/веса Light-ASD); CC BY 4.0 (разметка AVA) |
| **COCO 2017** (косвенно, через готовые веса `YOLOX-nano` и `RTMPose-s`) | https://cocodataset.org/ | `train2017` (авторы Megvii YOLOX и OpenMMLab MMPose) | `pose` (`pose_det.onnx`, `pose.onnx`) | CC BY 4.0 (разметка) |
| **Body7** (косвенно, через готовые веса `RTMPose-s`: COCO + AI Challenger + CrowdPose + MPII + Sub-JHMDB + Halpe + PoseTrack) | https://github.com/open-mmlab/mmpose | предобученные веса `rtmpose-s_simcc-body7` (авторы OpenMMLab) + статическая INT8 `QDQ S8S8` калибровка на **`data/pose/dev/`** (голова и attention оставлены в FP32; `test` не использовался) | `pose` (`pose.onnx`) | Apache-2.0 (веса); смешанные лицензии датасетов Body7 |

## Готовые веса / Pretrained weights
| модель / model | ссылка / link | на каких данных учена (по описанию авторов) | для какой задачи | лицензия |
|---|---|---|---|---|
| `timm/mobilenetv3_small_100` | https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k | ImageNet-1k (инициализация, далее дообучена на FairFace `train` либо RGB AffectNet/RAF-DB/FairFace/`mood/dev`; для `age_v5_kd_a` дистилляция от `EffNetV2-S` + `ConvNeXt-S`) | `age` (`age_v5_kd_a.onnx`, `age_v4_c.onnx`), `mood` (`mood_v9_cb.onnx`, `mood_v9_ka.onnx`) | Apache-2.0 |
| `timm/tf_efficientnetv2_s.in21k_ft_in1k` + `timm/convnext_small.fb_in22k_ft_in1k` (**только учителя для KD**) | https://huggingface.co/timm | ImageNet-21k/22k → `FairFace train` (в контейнер не входят, использованы для мягких таргетов `age_v5_kd_a.onnx`) | `age` (`age_v5_kd_a.onnx`, KD teacher) | Apache-2.0 |
| `timm/mobilenetv3_large_100` | https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k | ImageNet-1k (инициализация, далее дообучена на HaGRIDv2 `train` + `gestures/dev`) | `gestures` (`gestures.onnx`) | Apache-2.0 |
| `HSEmotion enet_b2_8.pt` / `enet_b0_8_best_afew.pt` (**только учитель для KD**) | https://github.com/av-savchenko/face-emotion-recognition | AffectNet (8 эмоций; использован **только** как учитель при обучении `mood_v9`, в контейнер не входит) | `mood` (`mood_v9_*`, KD teacher) | Apache-2.0 |
| `Junhua-Liao/Light-ASD` (`pretrain_AVA_CVPR.model`) | https://github.com/Junhua-Liao/Light-ASD | AVA-ActiveSpeaker `train` — **строго причинное скользящее окно**: `av` `W=25` с точным кольцевым кэшем `asd_ring_exact_qdq.onnx` (`QDQ S8S8`, калибровка на серых лицах из `data/mood/dev/`) + `light_asd_av_head.onnx`; `v` `W=12` с `light_asd_vis_ring_fast.onnx` + `light_asd_v_head.onnx` | `asd` (`asd_ring_exact_qdq.onnx`, `light_asd_av_head.onnx`, `light_asd_vis_ring_fast.onnx`, `light_asd_v_head.onnx`) | MIT |
| `Megvii-BaseDetection/YOLOX` (`yolox_nano.onnx@416`, зеркало `Heliosoph/yolox-onnx`) | https://huggingface.co/Heliosoph/yolox-onnx | COCO 2017 (`train2017`, детектор людей) | `pose` (`pose_det.onnx`) | **Apache-2.0** |
| `OpenMMLab RTMPose-s` (`rtmpose-s.onnx@256×192`, зеркало `bukuroo/RTMPose-ONNX`) | https://huggingface.co/bukuroo/RTMPose-ONNX | Body7 (`COCO` + `AI Challenger` + `CrowdPose` + `MPII` + `Sub-JHMDB` + `Halpe` + `PoseTrack`) | `pose` (`pose.onnx`) | **Apache-2.0** |

> **Не вошли в образ (не сдаются, код выхода `3`):** `teach` (CORe50 / DINOv2 / MobilenetV3-Large) и `lips`.  
> **Примечание о пересечениях:**  
> - Для `asd` (`pretrain_AVA_CVPR.model`) и `pose` (`YOLOX-nano`, `RTMPose-s`) используются готовые веса авторов, которые обучались на `AVA-ActiveSpeaker train` и `COCO train2017` / `Body7` соответственно. Мы честно декларируем это согласно `SUBMISSION.md` §3.6; итоговое ранжирование выполняется на скрытых данных.  
> - **Во всём образе НЕТ ни одной AGPL-3.0 зависимости!**  
> - Выборка **`test` не использовалась** ни для обучения, ни для выбора чекпоинтов, ни для калибровки порогов (`logit_bias` для `age` равен `[0, 0, 0]`; `logit_bias` для `mood` равен `[0, 0, 0, 0]`; `gesture_min_prob = 0.6` выбран строго на `gestures/dev`; `notebook_v4_s2` выбран строго по `dev_va = 1.0000`).

## Данные задания / Task data
* Учили ли на `dev`: **да** (`mood`: `actor`-split внутри `data/mood/dev/`; `gestures`: Stage 2 на `data/gestures/dev/` и калибровка `gesture_min_prob = 0.6`; `notebook`: Stage 2 на `32` листах `data/notebook/dev/` с отложенными `8` листами `dev_va`; `pose`: статическая INT8 `QDQ S8S8` калибровка `RTMPose-s` на кропах из `data/pose/dev/`; `asd`: пороги `W=25` `thr=0.11` и `W=12` `thr=0.30` выбраны на `data/asd/dev/`, `asd_ring_exact_qdq.onnx` калиброван на серых лицах из `data/mood/dev/`).
* На `test` учить нельзя: **`test` НЕ использовался ни для обучения, ни для выбора чекпоинтов, ни для калибровки порогов.**
* Из AVA-ActiveSpeaker использовали только train: **да** (`pretrain_AVA_CVPR.model` обучен авторами `Light-ASD` на AVA-ActiveSpeaker `train`).
* Фильмы `test` (`data/asd/test/manifest.tsv`) из обучения исключили: **да** (в собственном обучении v1 и в `pretrain_AVA_CVPR.model` по описанию авторов Light-ASD).  
  Films listed in `data/asd/test/manifest.tsv` were excluded from training: **yes**.
